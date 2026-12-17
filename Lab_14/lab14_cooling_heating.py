
"""
LAB 14: NUMERICAL MODELING OF COOLING AND HEATING PROCESSES USING ODEs
Method: Taylor Series Method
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

    # Define symbolic variables
    t, T = sp.symbols("t T")

    # Newton's Law of Cooling / Heating
    f = -k * (T - Ta)

    # Calculate successive derivatives symbolically
    derivatives = [T]
    current_expression = T

    for i in range(order):

        current_expression = (
            sp.diff(current_expression, t)
            + f * sp.diff(current_expression, T)
        )

        current_expression = sp.simplify(current_expression)

        derivatives.append(current_expression)

    # Automatic step size calculation
    h = (t_end - t_start) / N

    # Initial values
    times = [t_start]
    taylor_values = [T0]

    analytical_values = [
        Ta + (T0 - Ta) * math.exp(-k * (t_start - t_start))
    ]

    # Store detailed calculations
    calculation_steps = []

    current_time = float(t_start)
    current_temperature = float(T0)

    # ======================================
    # Apply Taylor Series at every time step
    # ======================================

    for step_number in range(1, N + 1):

        next_time = t_start + step_number * h

        # Current temperature at the beginning
        old_temperature = current_temperature

        # Store Taylor terms
        terms = []
        derivative_values = []

        total_increment = 0

        # Calculate each derivative and Taylor term
        for n in range(1, order + 1):

            derivative_value = float(
                derivatives[n].subs({
                    t: current_time,
                    T: current_temperature
                }).evalf()
            )

            derivative_values.append(derivative_value)

            term = (
                derivative_value
                * (h ** n)
                / math.factorial(n)
            )

            terms.append(term)

            total_increment += term

        # New temperature using Taylor formula
        current_temperature = old_temperature + total_increment

        # Analytical solution
        exact_temperature = (
            Ta + (T0 - Ta) *
            math.exp(-k * (next_time - t_start))
        )

        # Error calculations
        absolute_error = abs(
            current_temperature - exact_temperature
        )

        if abs(exact_temperature) > 1e-12:
            relative_error = (
                absolute_error / abs(exact_temperature)
            ) * 100
        else:
            relative_error = 0.0

        # Store results
        times.append(next_time)
        taylor_values.append(current_temperature)
        analytical_values.append(exact_temperature)

        # Save step-by-step calculation details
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

    # ======================================
    # Create Results DataFrame
    # ======================================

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


# ==========================================
# 3. MAIN GUI APPLICATION
# ==========================================

class Lab14Application:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Lab 14 - Newton's Law of Cooling and Heating"
        )

        self.root.geometry("1250x850")

        self.root.minsize(1000, 700)

        self.results = None
        self.derivatives = None
        self.calculation_steps = None
        self.step_size = None

        # ==================================
        # TITLE
        # ==================================

        title = ttk.Label(
            root,
            text="LAB 14: COOLING AND HEATING PROCESSES USING ODEs",
            font=("Arial", 17, "bold")
        )

        title.pack(pady=10)

        subtitle = ttk.Label(
            root,
            text="Newton's Law of Cooling | Taylor Series Method",
            font=("Arial", 11)
        )

        subtitle.pack(pady=3)

        # ==================================
        # INPUT SECTION
        # ==================================

        input_frame = ttk.LabelFrame(
            root,
            text="Enter Model Parameters"
        )

        input_frame.pack(
            fill="x",
            padx=12,
            pady=10
        )

        fields = [
            ("Initial Temperature T0 (°C)", "100"),
            ("Ambient Temperature Ta (°C)", "25"),
            ("Cooling Constant k", "0.1"),
            ("Starting Time", "0"),
            ("Ending Time", "10"),
            ("Number of Steps (N)", "10"),
            ("Taylor Order", "4")
        ]

        self.entries = {}

        for i, (label, default) in enumerate(fields):

            row = i // 4
            col = (i % 4) * 2

            ttk.Label(
                input_frame,
                text=label
            ).grid(
                row=row,
                column=col,
                padx=8,
                pady=8,
                sticky="w"
            )

            entry = ttk.Entry(
                input_frame,
                width=13
            )

            entry.insert(0, default)

            entry.grid(
                row=row,
                column=col + 1,
                padx=8,
                pady=8
            )

            self.entries[label] = entry

        # ==================================
        # BUTTONS
        # ==================================

        button_frame = ttk.Frame(root)

        button_frame.pack(
            fill="x",
            padx=12,
            pady=5
        )

        ttk.Button(
            button_frame,
            text="Calculate Results",
            command=self.calculate
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="Save All Outputs",
            command=self.save_outputs
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="Clear Results",
            command=self.clear_results
        ).pack(side="left", padx=5)

        # ==================================
        # MODEL INFORMATION
        # ==================================

        model_label = ttk.Label(
            root,
            text=(
                "ODE: dT/dt = -k(T - Ta)    |    "
                "Analytical: T(t) = Ta + (T0 - Ta)e^(-k(t-t0))"
            ),
            font=("Arial", 10, "bold")
        )

        model_label.pack(pady=7)

        self.step_label = ttk.Label(
            root,
            text="Calculated Step Size: Not calculated yet",
            font=("Arial", 10, "bold")
        )

        self.step_label.pack(pady=3)

        # ==================================
        # NOTEBOOK TABS
        # ==================================

        self.notebook = ttk.Notebook(root)

        self.notebook.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=8
        )

        self.create_results_tab()
        self.create_derivatives_tab()
        self.create_calculations_tab()
        self.create_graph_tabs()

        # ==================================
        # STATUS BAR
        # ==================================

        self.status = ttk.Label(
            root,
            text="Enter parameters and click Calculate Results."
        )

        self.status.pack(
            anchor="w",
            padx=15,
            pady=5
        )

    # ======================================
    # RESULTS TABLE TAB
    # ======================================

    def create_results_tab(self):

        frame = ttk.Frame(self.notebook)

        self.notebook.add(
            frame,
            text="Numerical Results"
        )

        columns = (
            "time",
            "taylor",
            "analytical",
            "absolute",
            "relative"
        )

        self.result_tree = ttk.Treeview(
            frame,
            columns=columns,
            show="headings"
        )

        headings = [
            ("time", "Time"),
            ("taylor", "Taylor Temperature"),
            ("analytical", "Analytical Temperature"),
            ("absolute", "Absolute Error"),
            ("relative", "Relative Error (%)")
        ]

        for col, heading in headings:

            self.result_tree.heading(
                col,
                text=heading
            )

            self.result_tree.column(
                col,
                width=190,
                anchor="center"
            )

        scrollbar = ttk.Scrollbar(
            frame,
            orient="vertical",
            command=self.result_tree.yview
        )

        self.result_tree.configure(
            yscrollcommand=scrollbar.set
        )

        self.result_tree.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

    # ======================================
    # DERIVATIVES TAB
    # ======================================

    def create_derivatives_tab(self):

        frame = ttk.Frame(self.notebook)

        self.notebook.add(
            frame,
            text="Successive Derivatives"
        )

        self.derivative_text = tk.Text(
            frame,
            font=("Consolas", 11),
            wrap="word"
        )

        self.derivative_text.pack(
            fill="both",
            expand=True,
            padx=8,
            pady=8
        )

    # ======================================
    # STEP-BY-STEP CALCULATION TAB
    # ======================================

    def create_calculations_tab(self):

        frame = ttk.Frame(self.notebook)

        self.notebook.add(
            frame,
            text="Step-by-Step Calculations"
        )

        self.calculation_text = tk.Text(
            frame,
            font=("Consolas", 10),
            wrap="word"
        )

        scrollbar = ttk.Scrollbar(
            frame,
            orient="vertical",
            command=self.calculation_text.yview
        )

        self.calculation_text.configure(
            yscrollcommand=scrollbar.set
        )

        self.calculation_text.pack(
            side="left",
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

    # ======================================
    # GRAPH TABS
    # ======================================

    def create_graph_tabs(self):

        self.graph_tabs = {}

        graph_names = [
            "Taylor Graph",
            "Analytical Graph",
            "Comparison Graph",
            "Error Analysis Graph"
        ]

        for name in graph_names:

            frame = ttk.Frame(self.notebook)

            self.notebook.add(
                frame,
                text=name
            )

            figure = Figure(
                figsize=(8, 5),
                dpi=100
            )

            axes = figure.add_subplot(111)

            axes.grid(True)

            canvas = FigureCanvasTkAgg(
                figure,
                master=frame
            )

            canvas.get_tk_widget().pack(
                fill="both",
                expand=True
            )

            self.graph_tabs[name] = {
                "frame": frame,
                "figure": figure,
                "axes": axes,
                "canvas": canvas
            }

    # ======================================
    # READ AND VALIDATE INPUTS
    # ======================================

    def get_parameters(self):

        values = [
            float(entry.get())
            for entry in self.entries.values()
        ]

        T0, Ta, k, t_start, t_end, N, order = values

        if k <= 0:
            raise ValueError(
                "Cooling constant k must be greater than zero."
            )

        if t_end <= t_start:
            raise ValueError(
                "Ending time must be greater than starting time."
            )

        if not N.is_integer() or N <= 0:
            raise ValueError(
                "Number of steps must be a positive whole number."
            )

        if not order.is_integer() or not 1 <= order <= 10:
            raise ValueError(
                "Taylor order must be a whole number from 1 to 10."
            )

        return (
            T0,
            Ta,
            k,
            t_start,
            t_end,
            int(N),
            int(order)
        )

    # ======================================
    # MAIN CALCULATION
    # ======================================

    def calculate(self):

        try:

            parameters = self.get_parameters()

            (
                T0,
                Ta,
                k,
                t_start,
                t_end,
                N,
                order
            ) = parameters

            (
                self.results,
                self.derivatives,
                self.calculation_steps,
                self.step_size
            ) = solve_taylor(*parameters)

            self.display_results()
            self.display_derivatives()
            self.display_step_calculations()
            self.draw_all_graphs()

            self.step_label.config(
                text=f"Calculated Step Size: h = {self.step_size:.8f}"
            )

            self.status.config(
                text="All calculations and graphs generated successfully."
            )

        except Exception as error:

            messagebox.showerror(
                "Calculation Error",
                str(error)
            )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    def display_results(self):

        for item in self.result_tree.get_children():

            self.result_tree.delete(item)

        for _, row in self.results.iterrows():

            self.result_tree.insert(
                "",
                "end",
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

    def display_derivatives(self):

        self.derivative_text.delete(
            "1.0",
            "end"
        )

        self.derivative_text.insert(
            "end",
            "NEWTON'S LAW OF COOLING / HEATING\n"
        )

        self.derivative_text.insert(
            "end",
            "ODE: dT/dt = -k(T - Ta)\n\n"
        )

        self.derivative_text.insert(
            "end",
            "SUCCESSIVE SYMBOLIC DERIVATIVES\n\n"
        )

        for i, expression in enumerate(
            self.derivatives[1:],
            start=1
        ):

            self.derivative_text.insert(
                "end",
                f"Derivative {i}:\n"
                f"d^{i}T/dt^{i} = {sp.sstr(expression)}\n\n"
            )

        self.derivative_text.insert(
            "end",
            "\nTAYLOR SERIES FORMULA\n\n"
            "T(t+h) = T(t) + T'(t)h + T''(t)h^2/2! "
            "+ T'''(t)h^3/3! + ...\n"
        )

    # ======================================
    # DISPLAY STEP-BY-STEP CALCULATIONS
    # ======================================

    def display_step_calculations(self):

        self.calculation_text.delete(
            "1.0",
            "end"
        )

        self.calculation_text.insert(
            "end",
            "LAB 14 - DETAILED TAYLOR SERIES CALCULATIONS\n"
        )

        self.calculation_text.insert(
            "end",
            "=" * 65 + "\n\n"
        )

        self.calculation_text.insert(
            "end",
            "STEP SIZE CALCULATION\n\n"
        )

        self.calculation_text.insert(
            "end",
            "h = (Ending Time - Starting Time) / Number of Steps\n"
        )

        self.calculation_text.insert(
            "end",
            f"h = {self.entries['Ending Time'].get()} - "
            f"{self.entries['Starting Time'].get()} "
            f"divided by {self.entries['Number of Steps (N)'].get()}\n"
        )

        self.calculation_text.insert(
            "end",
            f"h = {self.step_size:.8f}\n\n"
        )

        for item in self.calculation_steps:

            self.calculation_text.insert(
                "end",
                "\n" + "=" * 65 + "\n"
            )

            self.calculation_text.insert(
                "end",
                f"STEP {item['Step']}\n"
            )

            self.calculation_text.insert(
                "end",
                "=" * 65 + "\n\n"
            )

            self.calculation_text.insert(
                "end",
                f"Current Time = {item['Current Time']:.8f}\n"
            )

            self.calculation_text.insert(
                "end",
                f"Next Time = {item['Next Time']:.8f}\n"
            )

            self.calculation_text.insert(
                "end",
                f"Step Size h = {item['Step Size']:.8f}\n"
            )

            self.calculation_text.insert(
                "end",
                f"Previous Temperature = "
                f"{item['Previous Temperature']:.10f}\n\n"
            )

            self.calculation_text.insert(
                "end",
                "SUCCESSIVE DERIVATIVE VALUES\n\n"
            )

            for n, value in enumerate(
                item["Derivative Values"],
                start=1
            ):

                self.calculation_text.insert(
                    "end",
                    f"T^({n}) = {value:.10f}\n"
                )

            self.calculation_text.insert(
                "end",
                "\nTAYLOR SERIES TERMS\n\n"
            )

            for n, term in enumerate(
                item["Taylor Terms"],
                start=1
            ):

                self.calculation_text.insert(
                    "end",
                    f"Term {n} = {term:.12f}\n"
                )

            self.calculation_text.insert(
                "end",
                f"\nTotal Increment = "
                f"{item['Total Increment']:.12f}\n"
            )

            self.calculation_text.insert(
                "end",
                "\nTAYLOR APPROXIMATION\n"
            )

            self.calculation_text.insert(
                "end",
                f"T(next) = {item['Previous Temperature']:.10f} "
                f"+ {item['Total Increment']:.12f}\n"
            )

            self.calculation_text.insert(
                "end",
                f"T(next) = {item['Taylor Temperature']:.10f}\n\n"
            )

            self.calculation_text.insert(
                "end",
                "ANALYTICAL SOLUTION\n"
            )

            self.calculation_text.insert(
                "end",
                f"T(next) = "
                f"{item['Analytical Temperature']:.10f}\n\n"
            )

            self.calculation_text.insert(
                "end",
                "ERROR ANALYSIS\n"
            )

            self.calculation_text.insert(
                "end",
                f"Absolute Error = "
                f"{item['Absolute Error']:.12f}\n"
            )

            self.calculation_text.insert(
                "end",
                f"Relative Error = "
                f"{item['Relative Error (%)']:.8f}%\n"
            )

    # ======================================
    # DRAW FOUR SEPARATE GRAPHS
    # ======================================

    def draw_all_graphs(self):

        times = self.results["Time"]

        taylor = self.results["Taylor Temperature"]

        analytical = self.results["Analytical Temperature"]

        absolute_error = self.results["Absolute Error"]

        relative_error = self.results["Relative Error (%)"]

        # ----------------------------------
        # GRAPH 1: TAYLOR METHOD
        # ----------------------------------

        axes = self.graph_tabs["Taylor Graph"]["axes"]

        axes.clear()

        axes.plot(
            times,
            taylor,
            marker="o",
            label="Taylor Series Method"
        )

        axes.set_title("Temperature Using Taylor Series Method")

        axes.set_xlabel("Time")

        axes.set_ylabel("Temperature (°C)")

        axes.legend()

        axes.grid(True)

        self.finish_graph("Taylor Graph")

        # ----------------------------------
        # GRAPH 2: ANALYTICAL SOLUTION
        # ----------------------------------

        axes = self.graph_tabs["Analytical Graph"]["axes"]

        axes.clear()

        axes.plot(
            times,
            analytical,
            marker="s",
            linestyle="--",
            label="Analytical Solution"
        )

        axes.set_title("Temperature Using Analytical Solution")

        axes.set_xlabel("Time")

        axes.set_ylabel("Temperature (°C)")

        axes.legend()

        axes.grid(True)

        self.finish_graph("Analytical Graph")

        # ----------------------------------
        # GRAPH 3: COMPARISON
        # ----------------------------------

        axes = self.graph_tabs["Comparison Graph"]["axes"]

        axes.clear()

        axes.plot(
            times,
            taylor,
            marker="o",
            label="Taylor Series Method"
        )

        axes.plot(
            times,
            analytical,
            linestyle="--",
            marker="s",
            label="Analytical Solution"
        )

        axes.set_title("Comparison of Numerical and Analytical Solutions")

        axes.set_xlabel("Time")

        axes.set_ylabel("Temperature (°C)")

        axes.legend()

        axes.grid(True)

        self.finish_graph("Comparison Graph")

        # ----------------------------------
        # GRAPH 4: ERROR ANALYSIS
        # ----------------------------------

        axes = self.graph_tabs["Error Analysis Graph"]["axes"]

        axes.clear()

        axes.plot(
            times,
            absolute_error,
            marker="o",
            label="Absolute Error"
        )

        axes.plot(
            times,
            relative_error,
            marker="s",
            linestyle="--",
            label="Relative Error (%)"
        )

        axes.set_title("Error Analysis of Taylor Series Method")

        axes.set_xlabel("Time")

        axes.set_ylabel("Error")

        axes.legend()

        axes.grid(True)

        self.finish_graph("Error Analysis Graph")

    def finish_graph(self, name):

        graph = self.graph_tabs[name]

        graph["figure"].tight_layout()

        graph["canvas"].draw()

    # ======================================
    # SAVE ALL OUTPUTS
    # ======================================

    def save_outputs(self):

        if self.results is None:

            messagebox.showwarning(
                "No Results",
                "Please calculate the results first."
            )

            return

        try:

            # Save result table
            self.results.to_csv(
                os.path.join(
                    OUTPUT_FOLDER,
                    "lab14_results.csv"
                ),
                index=False
            )

            # Save step-by-step calculations
            with open(
                os.path.join(
                    OUTPUT_FOLDER,
                    "lab14_step_by_step.txt"
                ),
                "w",
                encoding="utf-8"
            ) as file:

                file.write(
                    self.calculation_text.get(
                        "1.0",
                        "end"
                    )
                )

            # Save derivative expressions
            with open(
                os.path.join(
                    OUTPUT_FOLDER,
                    "lab14_derivatives.txt"
                ),
                "w",
                encoding="utf-8"
            ) as file:

                file.write(
                    "Newton's Law of Cooling / Heating\n"
                )

                file.write(
                    "ODE: dT/dt = -k(T - Ta)\n\n"
                )

                for i, expression in enumerate(
                    self.derivatives[1:],
                    start=1
                ):

                    file.write(
                        f"Derivative {i}: "
                        f"{sp.sstr(expression)}\n"
                    )

            # Save each graph separately
            graph_files = {
                "Taylor Graph": "lab14_taylor_graph.png",
                "Analytical Graph": "lab14_analytical_graph.png",
                "Comparison Graph": "lab14_comparison_graph.png",
                "Error Analysis Graph": "lab14_error_analysis_graph.png"
            }

            for name, filename in graph_files.items():

                self.graph_tabs[name]["figure"].savefig(
                    os.path.join(OUTPUT_FOLDER, filename),
                    dpi=300,
                    bbox_inches="tight"
                )

            messagebox.showinfo(
                "Output Saved",
                "All output files saved successfully in Lab_14 folder."
            )

            self.status.config(
                text=f"All files saved in {os.path.abspath(OUTPUT_FOLDER)}"
            )

        except Exception as error:

            messagebox.showerror(
                "Saving Error",
                str(error)
            )

    # ======================================
    # CLEAR RESULTS
    # ======================================

    def clear_results(self):

        for item in self.result_tree.get_children():

            self.result_tree.delete(item)

        self.derivative_text.delete(
            "1.0",
            "end"
        )

        self.calculation_text.delete(
            "1.0",
            "end"
        )

        for graph in self.graph_tabs.values():

            graph["axes"].clear()

            graph["axes"].grid(True)

            graph["canvas"].draw()

        self.results = None
        self.derivatives = None
        self.calculation_steps = None
        self.step_size = None

        self.step_label.config(
            text="Calculated Step Size: Not calculated yet"
        )

        self.status.config(
            text="Results cleared."
        )


# ==========================================
# 4. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    root = tk.Tk()

    app = Lab14Application(root)

    root.mainloop()
