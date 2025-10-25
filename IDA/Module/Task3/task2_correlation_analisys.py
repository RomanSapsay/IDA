import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy import stats
import tkinter as tk
from tkinter import ttk, messagebox


def generate_energy_data(samples=500):
    np.random.seed(42)
    
    temp = np.random.uniform(-10, 35, samples)
    hour = np.random.randint(0, 24, samples)
    weekday = np.random.randint(0, 7, samples)
    industry = np.random.uniform(0.3, 1.0, samples)
    solar = np.maximum(0, np.sin(hour / 24 * np.pi) * np.random.uniform(30, 80, samples))
    
    base_load = 800
    temp_effect = 8 * (temp - 18) ** 2
    time_effect = -400 * np.cos(hour / 24 * 2 * np.pi) + 150 * np.sin(hour / 24 * 4 * np.pi)
    weekend_effect = np.where(weekday >= 5, -250, 0)
    industry_effect = industry * 300
    solar_effect = -solar
    noise = np.random.normal(0, 25, samples)
    
    load = base_load + temp_effect + time_effect + weekend_effect + industry_effect + solar_effect + noise
    
    return pd.DataFrame({
        'Температура_C': temp,
        'Навантаження_МВт': load,
        'Година': hour,
        'День_тижня': weekday,
        'Промисловість': industry,
        'Сонце_МВт': solar
    })


def compute_pearson_correlation(x, y):
    n = len(x)
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    
    numerator = np.sum((x - mean_x) * (y - mean_y))
    denominator = np.sqrt(np.sum((x - mean_x)**2) * np.sum((y - mean_y)**2))
    
    return numerator / denominator if denominator != 0 else 0


def interpret_correlation(r_value):
    abs_r = abs(r_value)
    
    if abs_r < 0.3:
        strength = "дуже слабкий"
    elif abs_r < 0.5:
        strength = "слабкий"
    elif abs_r < 0.7:
        strength = "помірний"
    elif abs_r < 0.9:
        strength = "сильний"
    else:
        strength = "дуже сильний"
    
    direction = "позитивний" if r_value > 0 else "негативний" if r_value < 0 else "відсутній"
    
    return strength, direction


class CorrelationAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Кореляційний аналіз: Температура vs Системне навантаження")
        self.root.geometry("1400x800")
        self.root.configure(bg='#f0f0f0')
        
        self.dataset = None
        self.pearson_r = None
        
        self.create_widgets()
        
    def create_widgets(self):
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        header_frame.pack(fill='x', padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, 
                              text="КОРЕЛЯЦІЙНИЙ АНАЛІЗ ЕНЕРГОСИСТЕМИ",
                              font=('Arial', 20, 'bold'),
                              bg='#2c3e50', fg='white')
        title_label.pack(pady=15)
        
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        left_panel = tk.Frame(main_container, bg='white', relief='raised', bd=2)
        left_panel.pack(side='left', fill='both', padx=(0, 5), pady=0)
        left_panel.config(width=450)
        left_panel.pack_propagate(False)
        
        params_frame = tk.LabelFrame(left_panel, text="⚙ Параметри дослідження", 
                                     font=('Arial', 12, 'bold'),
                                     bg='white', fg='#2c3e50', padx=15, pady=15)
        params_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(params_frame, text="Кількість спостережень:", 
                font=('Arial', 10), bg='white').grid(row=0, column=0, sticky='w', pady=5)
        
        self.samples_var = tk.IntVar(value=500)
        samples_spinbox = tk.Spinbox(params_frame, from_=100, to=2000, increment=100,
                                    textvariable=self.samples_var, font=('Arial', 10),
                                    width=15)
        samples_spinbox.grid(row=0, column=1, sticky='ew', pady=5, padx=(10, 0))
        
        analyze_btn = tk.Button(params_frame, text="🔍 Виконати аналіз",
                               command=self.perform_analysis,
                               font=('Arial', 11, 'bold'),
                               bg='#3498db', fg='white',
                               activebackground='#2980b9',
                               cursor='hand2', relief='raised', bd=3,
                               padx=20, pady=10)
        analyze_btn.grid(row=1, column=0, columnspan=2, pady=15, sticky='ew')
        
        params_frame.columnconfigure(1, weight=1)
        
        results_frame = tk.LabelFrame(left_panel, text="📊 Результати обчислень",
                                     font=('Arial', 12, 'bold'),
                                     bg='white', fg='#2c3e50', padx=15, pady=15)
        results_frame.pack(fill='x', padx=10, pady=10)
        
        self.corr_label = tk.Label(results_frame, text="r = —",
                                   font=('Arial', 24, 'bold'),
                                   bg='white', fg='#e74c3c')
        self.corr_label.pack(pady=10)
        
        stats_frame = tk.Frame(results_frame, bg='white')
        stats_frame.pack(fill='x', pady=5)
        
        self.stats_labels = {}
        stats_fields = [
            ('Сила зв\'язку:', 'strength'),
            ('Напрямок:', 'direction'),
            ('R² (детермінація):', 'r_squared'),
            ('P-значення:', 'p_value'),
            ('Значущість:', 'significance')
        ]
        
        for i, (label_text, key) in enumerate(stats_fields):
            tk.Label(stats_frame, text=label_text, font=('Arial', 9, 'bold'),
                    bg='white', fg='#34495e').grid(row=i, column=0, sticky='w', pady=3)
            self.stats_labels[key] = tk.Label(stats_frame, text="—",
                                             font=('Arial', 9),
                                             bg='white', fg='#7f8c8d')
            self.stats_labels[key].grid(row=i, column=1, sticky='w', padx=(10, 0), pady=3)
        
        right_panel = tk.Frame(main_container, bg='white', relief='raised', bd=2)
        right_panel.pack(side='right', fill='both', expand=True, padx=(5, 0), pady=0)
        
        viz_label = tk.Label(right_panel, text="📈 Візуалізація даних",
                            font=('Arial', 14, 'bold'),
                            bg='white', fg='#2c3e50')
        viz_label.pack(pady=10)
        
        self.plot_frame = tk.Frame(right_panel, bg='white')
        self.plot_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.initial_message = tk.Label(self.plot_frame,
                                       text="Натисніть 'Виконати аналіз'\nдля генерації візуалізації",
                                       font=('Arial', 14),
                                       bg='white', fg='#95a5a6')
        self.initial_message.pack(expand=True)
        
    def perform_analysis(self):
        try:
            if self.initial_message:
                self.initial_message.destroy()
                self.initial_message = None
            
            samples = self.samples_var.get()
            self.dataset = generate_energy_data(samples)
            
            temp_values = self.dataset['Температура_C'].values
            load_values = self.dataset['Навантаження_МВт'].values
            
            self.pearson_r = compute_pearson_correlation(temp_values, load_values)
            strength, direction = interpret_correlation(self.pearson_r)
            
            _, p_value = stats.pearsonr(temp_values, load_values)
            r_squared = self.pearson_r ** 2
            
            self.corr_label.config(text=f"r = {self.pearson_r:.4f}")
            self.stats_labels['strength'].config(text=strength.capitalize())
            self.stats_labels['direction'].config(text=direction.capitalize())
            self.stats_labels['r_squared'].config(text=f"{r_squared:.4f} ({r_squared*100:.2f}%)")
            self.stats_labels['p_value'].config(text=f"{p_value:.6f}")
            significance = "ТАК (p < 0.05)" if p_value < 0.05 else "НІ (p ≥ 0.05)"
            self.stats_labels['significance'].config(text=significance)
            
            self.create_plots()
            
        except Exception as e:
            messagebox.showerror("Помилка", f"Виникла помилка при аналізі:\n{str(e)}")
    
    def create_plots(self):
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(9, 7), dpi=100)
        
        ax1 = fig.add_subplot(211)
        ax1.scatter(self.dataset['Температура_C'], self.dataset['Навантаження_МВт'],
                   alpha=0.5, s=25, color='steelblue', edgecolors='navy', linewidth=0.3)
        
        z = np.polyfit(self.dataset['Температура_C'], self.dataset['Навантаження_МВт'], 1)
        p = np.poly1d(z)
        temp_sorted = np.sort(self.dataset['Температура_C'])
        ax1.plot(temp_sorted, p(temp_sorted), "r--", linewidth=2,
                label=f'Лінійний тренд (r={self.pearson_r:.3f})', alpha=0.8)
        
        ax1.set_xlabel('Температура (°C)', fontsize=10, weight='bold')
        ax1.set_ylabel('Навантаження (МВт)', fontsize=10, weight='bold')
        ax1.set_title('Діаграма розсіювання: Температура vs Навантаження',
                     fontsize=11, weight='bold', pad=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='upper right', fontsize=9)
        
        ax2 = fig.add_subplot(212)
        temp_bins = pd.cut(self.dataset['Температура_C'], bins=8)
        grouped = self.dataset.groupby(temp_bins)['Навантаження_МВт'].mean()
        
        bars = ax2.bar(range(len(grouped)), grouped.values, color='coral',
                      alpha=0.7, edgecolor='darkred', linewidth=1.5)
        
        ax2.set_xlabel('Температурний діапазон', fontsize=10, weight='bold')
        ax2.set_ylabel('Середнє навантаження (МВт)', fontsize=10, weight='bold')
        ax2.set_title('Середнє навантаження за температурними інтервалами',
                     fontsize=11, weight='bold', pad=10)
        ax2.set_xticks(range(len(grouped)))
        ax2.set_xticklabels([f'{interval.left:.0f}-{interval.right:.0f}' 
                            for interval in grouped.index],
                           rotation=30, ha='right', fontsize=8)
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.0f}',
                    ha='center', va='bottom', fontsize=8, weight='bold')
        
        fig.tight_layout(pad=2.0)
        
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)


def main():
    root = tk.Tk()
    app = CorrelationAnalysisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()