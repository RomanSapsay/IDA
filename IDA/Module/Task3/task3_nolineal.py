import tkinter as tk
from tkinter import ttk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_squared_error

def generate_energy_data(samples=500):
    np.random.seed(np.random.randint(0, 10000))
    
    temperature = np.random.uniform(-15, 35, samples)
    
    base_load = 1200
    optimal_temp = 18
    
    system_load = base_load + 4.8 * (temperature - optimal_temp)**2
    
    time_factor = np.random.uniform(0.85, 1.15, samples)
    system_load *= time_factor
    
    noise = np.random.normal(0, 45, samples)
    system_load += noise
    
    system_load = np.clip(system_load, 800, 2500)
    
    return pd.DataFrame({
        'Температура': temperature,
        'Завантаження': system_load
    })

def parabolic_function(x, a, b, c):
    return a * (x - b)**2 + c

class EnergySystemAnalyzer:
    def __init__(self, master):
        self.master = master
        self.master.title("Нелінійний регресійний аналіз енергосистеми")
        self.master.geometry("1000x700")
        
        main_container = ttk.Frame(master, padding=15)
        main_container.pack(fill='both', expand=True)
        
        control_panel = ttk.Frame(main_container)
        control_panel.pack(side='top', fill='x', pady=(0, 10))
        
        ttk.Button(control_panel, text="🔄 Згенерувати новий датасет та виконати аналіз", 
                  command=self.run_analysis).pack(pady=5, ipady=8)
        
        chart_panel = ttk.LabelFrame(main_container, text="📈 Графічна візуалізація", padding=10)
        chart_panel.pack(fill='both', expand=True)
        
        self.fig = Figure(figsize=(10, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, chart_panel)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        self.run_analysis()
    
    def run_analysis(self):
        dataset = generate_energy_data(500)
        X_values = dataset['Температура'].values
        y_values = dataset['Завантаження'].values
        
        try:
            starting_guess = [5, 18, 1200]
            fitted_params, covariance_matrix = curve_fit(
                parabolic_function, X_values, y_values, p0=starting_guess
            )
            
            predictions = parabolic_function(X_values, *fitted_params)
            
            r_squared = r2_score(y_values, predictions)
            root_mse = np.sqrt(mean_squared_error(y_values, predictions))
            
            self.draw_plot(X_values, y_values, predictions, fitted_params, r_squared, root_mse)
            
        except Exception as error:
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, f"❌ Помилка: {str(error)}", 
                   ha='center', va='center', color='red', fontsize=12)
            self.canvas.draw()
    
    def draw_plot(self, x_vals, y_vals, predictions, params, r2, rmse):
        self.fig.clear()
        
        ax = self.fig.add_subplot(111)
        ax.scatter(x_vals, y_vals, alpha=0.4, s=35, c='steelblue', 
                  label='Фактичні дані', edgecolors='none')
        
        x_sorted = np.sort(x_vals)
        y_fitted = parabolic_function(x_sorted, *params)
        ax.plot(x_sorted, y_fitted, 'r-', linewidth=3, 
               label=f'Параболічна модель (R²={r2:.3f}, RMSE={rmse:.1f})')
        
        a_coef, b_coef, c_coef = params
        info_text = f'Модель: y = {a_coef:.3f}·(x - {b_coef:.2f})² + {c_coef:.1f}\n'
        info_text += f'Оптимальна температура: {b_coef:.2f}°C\n'
        info_text += f'Мінімальне завантаження: {c_coef:.1f} МВт'
        
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax.set_xlabel('Температура (°C)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Завантаження системи (МВт)', fontsize=12, fontweight='bold')
        ax.set_title('Нелінійна регресія: Температура vs Завантаження', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        self.fig.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    application = tk.Tk()
    analyzer = EnergySystemAnalyzer(application)
    application.mainloop()