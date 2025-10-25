import tkinter as tk
from tkinter import ttk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def create_system_data(num_records=600):
    np.random.seed(np.random.randint(0, 100000))
    
    hour = np.random.randint(0, 24, num_records)
    temp = np.random.uniform(-20, 40, num_records)
    weekday = np.random.randint(0, 7, num_records)
    industrial = np.random.uniform(0.4, 1.0, num_records)
    
    base = 1000
    load = np.full(num_records, base, dtype=float)
    
    load += 300 * np.sin(hour / 24 * 2 * np.pi) - 200
    
    load += 3.5 * (temp - 15)**2
    
    is_weekend = (weekday >= 5).astype(int)
    load -= is_weekend * 250
    
    load += industrial * 400
    
    load += np.random.normal(0, 50, num_records)
    
    load = np.clip(load, 600, 2800)
    
    return pd.DataFrame({
        'Година': hour,
        'Температура': temp,
        'День_тижня': weekday,
        'Активність': industrial,
        'Вихідний': is_weekend,
        'Навантаження': load
    })

class RegressionAnalyzer:
    def __init__(self, window):
        self.window = window
        self.window.title("Регресійний аналіз енергосистеми")
        self.window.geometry("1500x850")
        
        main_frame = ttk.Frame(window, padding=12)
        main_frame.pack(fill='both', expand=True)
        
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(side='top', fill='x', pady=(0, 10))
        
        ttk.Button(btn_frame, text="📊 Виконати новий аналіз", 
                  command=self.execute_analysis).pack(pady=5, ipady=8)
        
        viz_frame = ttk.Frame(main_frame)
        viz_frame.pack(fill='both', expand=True)
        
        self.create_visualization_area(viz_frame)
        
        self.execute_analysis()
    
    def create_visualization_area(self, parent):
        viz_frame = ttk.LabelFrame(parent, text="📈 Візуальне порівняння моделей", padding=8)
        viz_frame.pack(fill='both', expand=True)
        
        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, viz_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
    
    def execute_analysis(self):
        data = create_system_data(600)
        
        features = ['Година', 'Температура', 'Активність', 'Вихідний']
        target = 'Навантаження'
        
        X = data[features]
        y = data[target]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42
        )
        
        linear_model = LinearRegression()
        linear_model.fit(X_train, y_train)
        y_pred_linear = linear_model.predict(X_test)
        
        metrics_linear = {
            'R2': r2_score(y_test, y_pred_linear),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_linear)),
            'MAE': mean_absolute_error(y_test, y_pred_linear)
        }
        
        poly_transformer = PolynomialFeatures(degree=2, include_bias=False)
        X_train_poly = poly_transformer.fit_transform(X_train)
        X_test_poly = poly_transformer.transform(X_test)
        
        poly_model = LinearRegression()
        poly_model.fit(X_train_poly, y_train)
        y_pred_poly = poly_model.predict(X_test_poly)
        
        metrics_poly = {
            'R2': r2_score(y_test, y_pred_poly),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_poly)),
            'MAE': mean_absolute_error(y_test, y_pred_poly)
        }
        
        rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, 
                                        random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        y_pred_rf = rf_model.predict(X_test)
        
        metrics_rf = {
            'R2': r2_score(y_test, y_pred_rf),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
            'MAE': mean_absolute_error(y_test, y_pred_rf)
        }
        
        report = self.generate_report(
            linear_model, features, metrics_linear, 
            metrics_poly, metrics_rf, rf_model, data
        )
        
        self.create_plots(y_test, y_pred_linear, y_pred_poly, y_pred_rf,
                         metrics_linear, metrics_poly, metrics_rf,
                         linear_model, rf_model, features)
    
    def generate_report(self, model, features, m1, m2, m3, rf_model, data):
        report = "=" * 65 + "\n"
        report += "          ЗВІТ ПРО РЕГРЕСІЙНИЙ АНАЛІЗ\n"
        report += "   Прогнозування завантаження енергосистеми\n"
        report += "=" * 65 + "\n\n"
        
        report += "📊 ХАРАКТЕРИСТИКА ДАТАСЕТУ:\n"
        report += f"   Кількість спостережень: {len(data)}\n"
        report += f"   Навчальна вибірка: 70% ({int(len(data)*0.7)} записів)\n"
        report += f"   Тестова вибірка: 30% ({int(len(data)*0.3)} записів)\n"
        report += f"   Предиктори: {', '.join(features)}\n"
        report += f"   Цільова змінна: Навантаження (МВт)\n\n"
        
        report += "🔬 МАТЕМАТИЧНЕ РІВНЯННЯ (лінійна модель):\n"
        report += f"   Навантаження = {model.intercept_:.2f}\n"
        for feat, coef in zip(features, model.coef_):
            sign = "+" if coef >= 0 else "-"
            report += f"                  {sign} {abs(coef):.3f} × {feat}_норм\n"
        report += "\n"
        
        report += "📈 АНАЛІЗ ВПЛИВУ ЗМІННИХ:\n"
        coef_analysis = sorted(zip(features, model.coef_), 
                              key=lambda x: abs(x[1]), reverse=True)
        for i, (feat, coef) in enumerate(coef_analysis, 1):
            report += f"   {i}. {feat:20s}: {coef:+.4f}\n"
        report += "\n   Найбільший вплив має: " + coef_analysis[0][0] + "\n\n"
        
        report += "🎯 ПОРІВНЯННЯ МОДЕЛЕЙ:\n"
        report += f"{'Модель':<25} {'R²':>8} {'RMSE':>10} {'MAE':>10}\n"
        report += "-" * 55 + "\n"
        report += f"{'1. Лінійна регресія':<25} {m1['R2']:>8.4f} {m1['RMSE']:>10.2f} {m1['MAE']:>10.2f}\n"
        report += f"{'2. Поліноміальна (2°)':<25} {m2['R2']:>8.4f} {m2['RMSE']:>10.2f} {m2['MAE']:>10.2f}\n"
        report += f"{'3. Random Forest':<25} {m3['R2']:>8.4f} {m3['RMSE']:>10.2f} {m3['MAE']:>10.2f}\n\n"
        
        best_model = max([('Лінійна', m1['R2']), 
                         ('Поліноміальна', m2['R2']), 
                         ('Random Forest', m3['R2'])], 
                        key=lambda x: x[1])
        
        report += f"🏆 НАЙКРАЩА МОДЕЛЬ: {best_model[0]} (R² = {best_model[1]:.4f})\n\n"
        
        report += "💡 ВИСНОВКИ:\n"
        if m1['R2'] > 0.85:
            quality = "дуже високу"
        elif m1['R2'] > 0.70:
            quality = "високу"
        elif m1['R2'] > 0.50:
            quality = "помірну"
        else:
            quality = "низьку"
        
        report += f"   • Лінійна модель демонструє {quality} точність\n"
        report += f"     (R² = {m1['R2']:.3f}, пояснює {m1['R2']*100:.1f}% варіації)\n\n"
        
        improvement = ((m3['R2'] - m1['R2']) / m1['R2'] * 100)
        report += f"   • Random Forest покращує результат на {improvement:.1f}%\n"
        report += f"     порівняно з лінійною моделлю\n\n"
        
        report += f"   • Середня помилка прогнозу (RMSE) лінійної моделі:\n"
        report += f"     {m1['RMSE']:.1f} МВт (відносна похибка ~{m1['RMSE']/data['Навантаження'].mean()*100:.1f}%)\n\n"
        
        report += "📌 РЕКОМЕНДАЦІЇ:\n"
        if m3['R2'] - m1['R2'] > 0.1:
            report += "   Рекомендується використовувати Random Forest для\n"
            report += "   прогнозування, оскільки модель краще враховує\n"
            report += "   нелінійні залежності між змінними.\n"
        else:
            report += "   Лінійна модель є достатньо точною та більш\n"
            report += "   інтерпретованою для практичного застосування.\n"
        
        return report
    
    def create_plots(self, y_true, y_lin, y_poly, y_rf, 
                    m1, m2, m3, linear_model, rf_model, features):
        self.figure.clear()
        
        ax1 = self.figure.add_subplot(1, 3, 1)
        ax1.scatter(y_true, y_lin, alpha=0.5, s=20, c='#3498db')
        min_v, max_v = y_true.min(), y_true.max()
        ax1.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Ідеал')
        ax1.set_xlabel('Реальні значення (МВт)', fontsize=9)
        ax1.set_ylabel('Прогноз (МВт)', fontsize=9)
        ax1.set_title(f'Лінійна модель\nR²={m1["R2"]:.3f}', fontsize=10, fontweight='bold')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        ax2 = self.figure.add_subplot(1, 3, 2)
        ax2.scatter(y_true, y_poly, alpha=0.5, s=20, c='#e74c3c')
        ax2.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Ідеал')
        ax2.set_xlabel('Реальні значення (МВт)', fontsize=9)
        ax2.set_ylabel('Прогноз (МВт)', fontsize=9)
        ax2.set_title(f'Поліноміальна модель\nR²={m2["R2"]:.3f}', fontsize=10, fontweight='bold')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        ax3 = self.figure.add_subplot(1, 3, 3)
        ax3.scatter(y_true, y_rf, alpha=0.5, s=20, c='#2ecc71')
        ax3.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Ідеал')
        ax3.set_xlabel('Реальні значення (МВт)', fontsize=9)
        ax3.set_ylabel('Прогноз (МВт)', fontsize=9)
        ax3.set_title(f'Random Forest\nR²={m3["R2"]:.3f}', fontsize=10, fontweight='bold')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        self.figure.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = RegressionAnalyzer(root)
    root.mainloop()