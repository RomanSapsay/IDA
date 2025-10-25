import tkinter as tk
from tkinter import ttk, scrolledtext
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


class PowerSystemDataGenerator:
    
    @staticmethod
    def generate_dataset(n_samples=300):
        np.random.seed(42)
        
        voltage = np.random.uniform(210, 240, n_samples)
        current = np.random.uniform(50, 200, n_samples)
        temperature = np.random.uniform(20, 95, n_samples)
        load_percent = np.random.uniform(30, 100, n_samples)
        frequency = np.random.uniform(49.5, 50.5, n_samples)
        
        status_labels = []
        for i in range(n_samples):
            v, c, t, l, f = voltage[i], current[i], temperature[i], load_percent[i], frequency[i]
            
            if t > 85 or v < 215 or v > 235:
                status_labels.append('CRITICAL')
            elif t > 75 or l > 90 or abs(f - 50) > 0.3:
                status_labels.append('WARNING')
            elif l > 80 or t > 65 or c > 180:
                status_labels.append('ATTENTION')
            else:
                status_labels.append('NORMAL')
        
        df = pd.DataFrame({
            'Voltage': voltage,
            'Current': current,
            'Temperature': temperature,
            'LoadPercent': load_percent,
            'Frequency': frequency,
            'Status': status_labels
        })
        
        return df


class DecisionTreeAnalyzer:
    
    def __init__(self, max_depth=4, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.model = None
        self.feature_names = None
        self.class_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def prepare_data(self, dataframe):
        self.feature_names = ['Voltage', 'Current', 'Temperature', 'LoadPercent', 'Frequency']
        X = dataframe[self.feature_names].values
        y = dataframe['Status'].values
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        self.class_names = sorted(list(set(y)))
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_model(self):
        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            criterion='gini',
            random_state=42
        )
        self.model.fit(self.X_train, self.y_train)
    
    def evaluate_model(self):
        y_pred = self.model.predict(self.X_test)
        
        accuracy = accuracy_score(self.y_test, y_pred)
        
        conf_matrix = confusion_matrix(self.y_test, y_pred, labels=self.class_names)
        
        report = classification_report(self.y_test, y_pred, 
                                       target_names=self.class_names, 
                                       output_dict=True,
                                       zero_division=0)
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'report': report,
            'predictions': y_pred
        }
    
    def get_feature_importance(self):
        if self.model is None:
            return None
        return dict(zip(self.feature_names, self.model.feature_importances_))


class DecisionTreeApp:
    
    def __init__(self, root):
        self.root = root
        self.root.title("Дерево Рішень - Моніторинг Енергосистеми")
        self.root.geometry("1500x900")
        
        style = ttk.Style()
        style.theme_use('clam')
        
        self.data_generator = PowerSystemDataGenerator()
        self.analyzer = None
        self.current_df = None
        
        self.data_display = None
        self.tree_figure = None
        self.tree_canvas = None
        self.tree_axis = None
        self.metrics_table = None
        self.importance_figure = None
        self.importance_canvas = None
        self.importance_axis = None
        
        self.depth_var = tk.IntVar(value=4)
        self.min_samples_var = tk.IntVar(value=10)
        
        self.build_interface()
        self.train_and_visualize()
    
    def build_interface(self):
        main_frame = ttk.Frame(self.root, padding=(10, 10))
        main_frame.pack(fill="both", expand=True)
        
        self._build_control_panel(main_frame)
        
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill="both", expand=True, pady=(10, 0))
        
        left_panel = ttk.Frame(content_frame, width=450)
        left_panel.pack(side="left", fill="both", expand=False, padx=(0, 5))
        left_panel.pack_propagate(False)
        
        right_panel = ttk.Frame(content_frame)
        right_panel.pack(side="right", fill="both", expand=True, padx=(5, 0))
        
        self._build_data_section(left_panel)
        self._build_metrics_section(left_panel)
        self._build_tree_visualization(right_panel)
        self._build_importance_section(right_panel)
    
    def _build_control_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="Параметри Моделі", padding=10)
        control_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(control_frame, text="Максимальна глибина дерева:").grid(
            row=0, column=0, sticky='w', padx=5, pady=5
        )
        depth_scale = ttk.Scale(control_frame, from_=2, to=8, 
                               variable=self.depth_var, orient='horizontal')
        depth_scale.grid(row=0, column=1, sticky='ew', padx=5, pady=5)
        
        self.depth_label = ttk.Label(control_frame, text=str(self.depth_var.get()))
        self.depth_label.grid(row=0, column=2, padx=5, pady=5)
        
        ttk.Label(control_frame, text="Мін. зразків для розділення:").grid(
            row=1, column=0, sticky='w', padx=5, pady=5
        )
        samples_scale = ttk.Scale(control_frame, from_=5, to=30,
                                 variable=self.min_samples_var, orient='horizontal')
        samples_scale.grid(row=1, column=1, sticky='ew', padx=5, pady=5)
        
        self.samples_label = ttk.Label(control_frame, text=str(self.min_samples_var.get()))
        self.samples_label.grid(row=1, column=2, padx=5, pady=5)
        
        ttk.Button(control_frame, text="Перебудувати Дерево Рішень",
                  command=self.train_and_visualize).grid(
            row=2, column=0, columnspan=3, sticky='ew', padx=5, pady=10
        )
        
        control_frame.grid_columnconfigure(1, weight=1)
        
        depth_scale.config(command=lambda v: self._update_depth_label())
        samples_scale.config(command=lambda v: self._update_samples_label())
    
    def _update_depth_label(self):
        self.depth_label.config(text=str(int(self.depth_var.get())))
    
    def _update_samples_label(self):
        self.samples_label.config(text=str(int(self.min_samples_var.get())))
    
    def _build_data_section(self, parent):
        data_frame = ttk.LabelFrame(parent, text="Згенеровані Дані (перші 15 записів)", padding=10)
        data_frame.pack(fill="both", expand=True, pady=(0, 5))
        
        self.data_display = scrolledtext.ScrolledText(
            data_frame, wrap=tk.WORD, font=("Courier", 9), height=12
        )
        self.data_display.pack(fill="both", expand=True)
    
    def _build_metrics_section(self, parent):
        metrics_frame = ttk.LabelFrame(parent, text="Метрики Якості (Тестова Вибірка)", padding=10)
        metrics_frame.pack(fill="both", expand=True, pady=(5, 0))
        
        columns = ('metric', 'value')
        self.metrics_table = ttk.Treeview(metrics_frame, columns=columns, 
                                         show='headings', height=10)
        
        self.metrics_table.column('metric', width=200, anchor='w')
        self.metrics_table.heading('metric', text='Метрика')
        self.metrics_table.column('value', width=150, anchor='center')
        self.metrics_table.heading('value', text='Значення')
        
        self.metrics_table.tag_configure('header', background='#e0e0e0', font=('Helvetica', 10, 'bold'))
        self.metrics_table.tag_configure('normal', background='white')
        self.metrics_table.tag_configure('alt', background='#f5f5f5')
        
        self.metrics_table.pack(fill="both", expand=True)
    
    def _build_tree_visualization(self, parent):
        tree_frame = ttk.LabelFrame(parent, text="Візуалізація Дерева Рішень", padding=10)
        tree_frame.pack(fill="both", expand=True, pady=(0, 5))
        
        self.tree_figure = Figure(figsize=(10, 6), dpi=100)
        self.tree_axis = self.tree_figure.add_subplot(111)
        self.tree_canvas = FigureCanvasTkAgg(self.tree_figure, master=tree_frame)
        self.tree_canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def _build_importance_section(self, parent):
        importance_frame = ttk.LabelFrame(parent, text="Важливість Ознак", padding=10)
        importance_frame.pack(fill="both", expand=False, pady=(5, 0))
        
        self.importance_figure = Figure(figsize=(10, 3), dpi=100)
        self.importance_axis = self.importance_figure.add_subplot(111)
        self.importance_canvas = FigureCanvasTkAgg(self.importance_figure, master=importance_frame)
        self.importance_canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def train_and_visualize(self):
        print("Початок навчання дерева рішень...")
        
        self.current_df = self.data_generator.generate_dataset(n_samples=300)
        
        self.data_display.delete('1.0', tk.END)
        self.data_display.insert('1.0', self.current_df.head(15).to_string())
        
        self.analyzer = DecisionTreeAnalyzer(
            max_depth=int(self.depth_var.get()),
            min_samples_split=int(self.min_samples_var.get())
        )
        
        self.analyzer.prepare_data(self.current_df)
        self.analyzer.train_model()
        
        self._visualize_tree()
        
        self._display_metrics()
        
        self._display_feature_importance()
        
        print("Навчання та візуалізація завершені!")
    
    def _visualize_tree(self):
        self.tree_axis.clear()
        
        try:
            plot_tree(
                self.analyzer.model,
                feature_names=self.analyzer.feature_names,
                class_names=self.analyzer.class_names,
                filled=True,
                rounded=True,
                fontsize=9,
                ax=self.tree_axis,
                impurity=True,
                proportion=False
            )
            
            self.tree_figure.tight_layout()
            self.tree_canvas.draw()
        except Exception as e:
            self.tree_axis.text(0.5, 0.5, f"Помилка візуалізації:\n{str(e)}",
                               ha='center', va='center', color='red', fontsize=12)
            self.tree_canvas.draw()
            print(f"Помилка візуалізації дерева: {e}")
    
    def _display_metrics(self):
        self.metrics_table.delete(*self.metrics_table.get_children())
        
        try:
            metrics = self.analyzer.evaluate_model()
            
            self.metrics_table.insert('', 'end', 
                values=('Загальна точність (Accuracy)', f"{metrics['accuracy']:.4f}"),
                tags=('header',))
            
            self.metrics_table.insert('', 'end', values=('', ''), tags=('normal',))
            
            report = metrics['report']
            row_idx = 0
            
            for class_name in self.analyzer.class_names:
                if class_name in report:
                    class_metrics = report[class_name]
                    
                    tag = 'normal' if row_idx % 2 == 0 else 'alt'
                    
                    self.metrics_table.insert('', 'end',
                        values=(f'{class_name} - Precision', f"{class_metrics['precision']:.4f}"),
                        tags=(tag,))
                    self.metrics_table.insert('', 'end',
                        values=(f'{class_name} - Recall', f"{class_metrics['recall']:.4f}"),
                        tags=(tag,))
                    self.metrics_table.insert('', 'end',
                        values=(f'{class_name} - F1-Score', f"{class_metrics['f1-score']:.4f}"),
                        tags=(tag,))
                    self.metrics_table.insert('', 'end',
                        values=(f'{class_name} - Support', f"{int(class_metrics['support'])}"),
                        tags=(tag,))
                    
                    self.metrics_table.insert('', 'end', values=('', ''), tags=('normal',))
                    row_idx += 1
            
        except Exception as e:
            self.metrics_table.insert('', 'end',
                values=('Помилка обчислення метрик', str(e)),
                tags=('normal',))
            print(f"Помилка обчислення метрик: {e}")
    
    def _display_feature_importance(self):
        self.importance_axis.clear()
        
        try:
            importance_dict = self.analyzer.get_feature_importance()
            
            if importance_dict:
                features = list(importance_dict.keys())
                importances = list(importance_dict.values())
                
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
                bars = self.importance_axis.barh(features, importances, color=colors)
                
                self.importance_axis.set_xlabel('Важливість', fontsize=11)
                self.importance_axis.set_title('Важливість Ознак у Дереві Рішень', 
                                              fontsize=12, fontweight='bold')
                
                for bar, imp in zip(bars, importances):
                    width = bar.get_width()
                    self.importance_axis.text(width, bar.get_y() + bar.get_height()/2,
                                            f'{imp:.3f}',
                                            ha='left', va='center', 
                                            fontsize=10, fontweight='bold')
                
                self.importance_figure.tight_layout()
                self.importance_canvas.draw()
        except Exception as e:
            self.importance_axis.text(0.5, 0.5, f"Помилка відображення важливості:\n{str(e)}",
                                     ha='center', va='center', color='red')
            self.importance_canvas.draw()
            print(f"Помилка відображення важливості: {e}")


def main():
    root = tk.Tk()
    app = DecisionTreeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()