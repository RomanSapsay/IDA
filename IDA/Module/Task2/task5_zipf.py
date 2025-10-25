import tkinter as tk
from tkinter import ttk, scrolledtext
import numpy as np
import re
import collections
import random
import datetime 
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.feature_extraction.text import TfidfVectorizer


class LogSimulator:
    
    def __init__(self):
        self.base_timestamp = datetime.datetime(2025, 10, 24, 14, 30, 0)
        self.routine_messages = [
            "INFO: Connection stable substation_3",
            "INFO: Load normal substation_1",
            "WARN: Voltage fluctuation line_12",
            "INFO: Connection stable substation_2",
            "INFO: Load normal substation_4",
            "WARN: Voltage fluctuation line_18",
        ]
        self.emergency_sequence = [
            (1, "WARN: Voltage fluctuation line_18"),
            (2, "WARN: Voltage fluctuation line_18"),
            (3, "ERROR: Breaker trip line_18"),
            (4, "CRITICAL: Overload transformer_A substation_7"),
            (5, "ALERT: High temperature transformer_A substation_7"),
            (6, "CRITICAL: Overload transformer_A substation_7"),
            (7, "CRITICAL: FIRE detected substation_7 physical_damage"),
            (8, "ERROR: Communication loss substation_7"),
            (9, "ERROR: Breaker trip line_45"),
            (10, "CRITICAL: Cascade failure imminent network_sector_B")
        ]
    
    def create_log_entries(self, total_entries=1000):
        entries = []
        timestamp = self.base_timestamp
        emergency_idx = 0
        
        for entry_num in range(total_entries):
            timestamp += datetime.timedelta(seconds=random.randint(0, 1))
            
            if (emergency_idx < len(self.emergency_sequence) and 
                entry_num == 500 + self.emergency_sequence[emergency_idx][0]):
                message = self.emergency_sequence[emergency_idx][1]
                emergency_idx += 1
            else:
                message = random.choice(self.routine_messages)
            
            entries.append(f"[{timestamp}] {message}")
        
        return entries

class TextProcessor:
    
    @staticmethod
    def extract_tokens(text_content):
        cleaned = re.sub(r'\[.*?\]', '', text_content)
        cleaned = cleaned.lower()
        cleaned = re.sub(r'\b(info|warn|alert|critical|error)\b', '', cleaned)
        tokens = re.findall(r'\b[a-z_0-9]+\b', cleaned)
        tokens = [t for t in tokens if not t.isdigit()]
        return tokens


class NLPAnalyzer:
    """Аналізатор для дослідження закону Ципфа та TF-IDF."""
    
    def __init__(self):
        self.processor = TextProcessor()
    
    def analyze_zipf_distribution(self, log_entries):
        combined_text = " ".join(log_entries)
        all_tokens = re.findall(r'\b[a-z_0-9]+\b', combined_text.lower())
        
        frequency_map = collections.Counter(all_tokens)
        ranked_items = sorted(frequency_map.items(), key=lambda item: item[1], reverse=True)
        
        position_array = np.arange(1, len(ranked_items) + 1)
        count_array = [freq for term, freq in ranked_items]
        
        return position_array, count_array, ranked_items
    
    def compute_tfidf_weights(self, log_entries):
        vectorization_tool = TfidfVectorizer(tokenizer=self.processor.extract_tokens)
        weight_matrix = vectorization_tool.fit_transform(log_entries)
        
        vocabulary = np.array(vectorization_tool.get_feature_names_out())
        aggregated_scores = np.array(weight_matrix.sum(axis=0)).flatten()
        
        sorted_positions = aggregated_scores.argsort()[::-1]
        ranked_terms = [(vocabulary[pos], aggregated_scores[pos]) 
                       for pos in sorted_positions]
        
        return ranked_terms


class VisualizationManager:
    
    @staticmethod
    def plot_zipf_law(axis, rank_data, freq_data):
        axis.clear()
        axis.plot(np.log(rank_data), np.log(freq_data), 'r-', linewidth=2)
        axis.set_title("Закон Ципфа для логів енергосистеми")
        axis.set_xlabel("Log(Ранг слова)")
        axis.set_ylabel("Log(Частота слова)")
        axis.grid(True, alpha=0.3)
    
    @staticmethod
    def display_comparison_table(table_widget, freq_ranking, tfidf_ranking, rows=10):
        table_widget.delete(*table_widget.get_children())
        
        for position in range(rows):
            row_num = position + 1
            
            term_freq, count_freq = freq_ranking[position]
            
            if position < len(tfidf_ranking):
                term_tfidf, score_tfidf = tfidf_ranking[position]
            else:
                term_tfidf, score_tfidf = "-", 0.0
            
            table_widget.insert('', 'end', values=(
                row_num,
                term_freq,
                count_freq,
                term_tfidf,
                f"{score_tfidf:.4f}"
            ))


class LogAnalyzerApp:
    
    def __init__(self, root):
        self.root = root
        self.root.title("Аналізатор Логів Енергосистеми - Закон Ципфа та TF-IDF")
        self.root.geometry("1200x900")
        
        style = ttk.Style()
        style.theme_use('clam')
        
        self.simulator = LogSimulator()
        self.analyzer = NLPAnalyzer()
        self.vis_manager = VisualizationManager()
        
        self.log_display = None
        self.zipf_axis = None
        self.zipf_canvas = None
        self.comparison_table = None
        
        self.build_interface()
        self.execute_analysis()
    
    def build_interface(self):
      
        main_container = ttk.Frame(self.root, padding=(10, 10))
        main_container.pack(fill="both", expand=True)
        
        PANEL_WIDTH = 520
        left_panel = ttk.Frame(main_container, width=PANEL_WIDTH)
        left_panel.pack(side="left", fill="y", padx=10, expand=False)
        left_panel.pack_propagate(False)
        left_panel.grid_rowconfigure(0, weight=0)
        left_panel.grid_rowconfigure(1, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)
        
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side="right", fill="both", expand=True)
    
        self._build_control_section(left_panel)
        self._build_log_section(left_panel)
        self._build_zipf_section(right_panel)
        self._build_comparison_section(right_panel)
    

    def _build_control_section(self, parent):
        control_section = ttk.Frame(parent, padding=10)
        control_section.grid(row=0, column=0, sticky='ew')
        
        ttk.Button(control_section, text="Згенерувати та Проаналізувати Лог-файл",
                  command=self.execute_analysis).pack(fill='x', pady=5)
    
    def _build_log_section(self, parent):
        log_section = ttk.LabelFrame(parent, text="Симульований Журнал Тривог (N=1000)", padding=10)
        log_section.grid(row=1, column=0, sticky='nsew', pady=10)
        
        self.log_display = scrolledtext.ScrolledText(log_section, wrap=tk.WORD, height=20,
                                                     font=("Courier", 9), state='disabled')
        self.log_display.pack(fill="both", expand=True)
    
    def _build_zipf_section(self, parent):
        zipf_section = ttk.LabelFrame(parent, text="Доведення Закону Ципфа (Графік Ранг-Частота)", padding=10)
        zipf_section.pack(fill="both", expand=True)
        
        zipf_figure = Figure(figsize=(6, 4), dpi=100)
        self.zipf_axis = zipf_figure.add_subplot(111)
        self.zipf_canvas = FigureCanvasTkAgg(zipf_figure, master=zipf_section)
        self.zipf_canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def _build_comparison_section(self, parent):
        comparison_section = ttk.LabelFrame(parent, text="Аналіз Ваги Слів (Frequency vs. TF-IDF)", padding=10)
        comparison_section.pack(fill="both", expand=True, pady=10)
        
        columns = ('rank', 'freq_word', 'freq_val', 'tfidf_word', 'tfidf_val')
        self.comparison_table = ttk.Treeview(comparison_section, columns=columns, show='headings', height=10)
        
        self.comparison_table.column('rank', width=50, anchor='center')
        self.comparison_table.heading('rank', text='Ранг')
        self.comparison_table.column('freq_word', width=120, anchor='w')
        self.comparison_table.heading('freq_word', text='Топ за Частотою (Шум)')
        self.comparison_table.column('freq_val', width=80, anchor='e')
        self.comparison_table.heading('freq_val', text='Частота')
        self.comparison_table.column('tfidf_word', width=150, anchor='w')
        self.comparison_table.heading('tfidf_word', text='Топ за TF-IDF (Сигнал)')
        self.comparison_table.column('tfidf_val', width=80, anchor='e')
        self.comparison_table.heading('tfidf_val', text='Вага TF-IDF')
        
        self.comparison_table.pack(fill="both", expand=True)
    
    def execute_analysis(self):
        print("Початок аналізу логів енергосистеми...")
        
        log_data = self.simulator.create_log_entries()

        self.log_display.config(state='normal')
        self.log_display.delete('1.0', tk.END)
        self.log_display.insert('1.0', "\n".join(log_data))
        self.log_display.config(state='disabled')

        ranks, frequencies, freq_sorted = self.analyzer.analyze_zipf_distribution(log_data)
        tfidf_sorted = self.analyzer.compute_tfidf_weights(log_data)
        self.vis_manager.plot_zipf_law(self.zipf_axis, ranks, frequencies)
        self.zipf_canvas.draw()
        self.vis_manager.display_comparison_table(self.comparison_table, freq_sorted, tfidf_sorted)
        
        print("Аналіз успішно завершено.")


def main():
    root = tk.Tk()
    app = LogAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()